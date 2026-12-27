module

public import DirichletDivisor.FrequencyLocalized.KTermDispatch
public import DirichletDivisor.FrequencyLocalized.QuadKWindowValueAll
public import DirichletDivisor.FrequencyLocalized.QuadKWindowValueDc
public import DirichletDivisor.FrequencyLocalized.QuadKWindowValuePc
public import DirichletDivisor.FrequencyLocalized.QuadKWindowValueZc
public import DirichletDivisor.FrequencyLocalized.QuadKWindowValueAllc
public import DirichletDivisor.FrequencyLocalized.QuadKLevelChain

@[expose] public section

set_option linter.style.whitespace false

/-!
# Continuity of the rem ledger in the evaluator accuracies
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem xmomentErr_continuous (η α β θ c K w : ℝ) (j r : ℕ) (E : ℕ → ℝ → ℝ) (hE : ∀ i, Continuous (E i)) :
    Continuous fun p : ℝ × ℝ => xmomentErr η α β θ c K w p.2 j r (fun i => E i p.1) := by
  unfold xmomentErr
  fun_prop

@[fun_prop] theorem xmomentShiftErr_continuous (η α β c K xa xb : ℝ) (j r R m : ℕ) :
    Continuous fun p : ℝ × ℝ => xmomentShiftErr η α β c K xa xb p.1 p.2 j r R m := by
  unfold xmomentShiftErr xmomentErr
  fun_prop

@[fun_prop] theorem xmomentReflErr_continuous (η α β c K xa xb : ℝ) (j r R m : ℕ) :
    Continuous fun p : ℝ × ℝ => xmomentReflErr η α β c K xa xb p.1 p.2 j r R m := by
  unfold xmomentReflErr xmomentErr
  fun_prop

@[fun_prop] theorem qampErr_continuous (lam : ℂ) (a0 a1 a2 q0 q1 q2 c K xa xb η : ℝ) (j R m : ℕ) :
    Continuous fun p : ℝ × ℝ => qampErr lam a0 a1 a2 q0 q1 q2 c K xa xb p.1 p.2 η j R m := by
  unfold qampErr
  split_ifs
  · exact continuous_const.mul (xmomentShiftErr_continuous _ _ _ _ _ _ _ _ _ _ _)
  · exact continuous_const.mul (xmomentReflErr_continuous _ _ _ _ _ _ _ _ _ _ _)
  · exact continuous_const.mul ((xmomentShiftErr_continuous _ _ _ _ _ _ _ _ _ _ _).add continuous_const)

@[fun_prop] theorem kwinErrD_continuous (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ) :
    Continuous fun p : ℝ × ℝ => kwinErrD τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb p.1 p.2 δ η j R m b := by
  unfold kwinErrD
  fun_prop

@[fun_prop] theorem kwinErrDc_continuous (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ) :
    Continuous fun p : ℝ × ℝ => kwinErrDc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb p.1 p.2 δ η j R m b := by
  unfold kwinErrDc
  fun_prop

@[fun_prop] theorem kwinErrP_continuous (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ) :
    Continuous fun p : ℝ × ℝ => kwinErrP τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb p.1 p.2 δ η j R m b := by
  unfold kwinErrP
  fun_prop

@[fun_prop] theorem kwinErrPc_continuous (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ) :
    Continuous fun p : ℝ × ℝ => kwinErrPc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb p.1 p.2 δ η j R m b := by
  unfold kwinErrPc
  fun_prop

@[fun_prop] theorem kwinErrZ_continuous (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ) :
    Continuous fun p : ℝ × ℝ => kwinErrZ τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb p.1 p.2 δ η B j R m b := by
  unfold kwinErrZ
  fun_prop

@[fun_prop] theorem kwinErrZc_continuous (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ) :
    Continuous fun p : ℝ × ℝ => kwinErrZc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb p.1 p.2 δ η B j R m b := by
  unfold kwinErrZc
  fun_prop

@[fun_prop] theorem kwinErrAll_continuous (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ) :
    Continuous fun p : ℝ × ℝ => kwinErrAll τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb p.1 p.2 δ η B j R m b := by
  unfold kwinErrAll
  split_ifs <;> fun_prop

@[fun_prop] theorem kwinErrAllc_continuous (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ) :
    Continuous fun p : ℝ × ℝ => kwinErrAllc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb p.1 p.2 δ η B j R m b := by
  unfold kwinErrAllc
  split_ifs <;> fun_prop

@[fun_prop] theorem zeroErr_continuous (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ) :
    Continuous fun p : ℝ × ℝ => zeroErr cj τ γ b0 b1 b2 u q0 q1 q2 c K xa xb p.1 p.2 δ η j R m := by
  unfold zeroErr
  split_ifs <;> fun_prop

@[fun_prop] theorem lvErrP_continuous (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β q0 q1 q2 c K xa xb δ η : ℝ)
    (j R m : ℕ) (n0 : ℤ) (N : ℕ) :
    Continuous fun p : ℝ × ℝ => lvErrP cj τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb p.1 p.2 δ η j R m n0 N := by
  unfold lvErrP
  refine continuous_finsetSum _ (fun i _ => ?_)
  split_ifs <;> fun_prop

@[fun_prop] theorem ktErr_continuous (τ : ℝ) (t : KTd) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ) :
    Continuous fun p : ℝ × ℝ => ktErr τ t q0 q1 q2 c K xa xb p.1 p.2 δ η j R m := by
  unfold ktErr
  split_ifs <;> fun_prop

theorem schedRemErr_continuous (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ) :
    Continuous fun p : ℝ × ℝ => schedRemErr s0 n0 L q0 q1 q2 c K xa xb p.1 p.2 δ η j R m := by
  unfold schedRemErr
  refine continuous_finsetSum _ (fun l _ => ?_)
  fun_prop

theorem xmomentErr_zero (η α β θ c K w : ℝ) (j r : ℕ) :
    xmomentErr η α β θ c K w 0 j r (fun _ => 0) = 0 := by
  unfold xmomentErr; simp

theorem xmomentShiftErr_zero (η α β c K xa xb : ℝ) (j r R m : ℕ) :
    xmomentShiftErr η α β c K xa xb 0 0 j r R m = 0 := by
  unfold xmomentShiftErr; exact xmomentErr_zero _ _ _ _ _ _ _ _ _

theorem xmomentReflErr_zero (η α β c K xa xb : ℝ) (j r R m : ℕ) :
    xmomentReflErr η α β c K xa xb 0 0 j r R m = 0 := by
  unfold xmomentReflErr; exact xmomentErr_zero _ _ _ _ _ _ _ _ _

/-- The accuracy-free part of a quadratic-phase weight's ledger. -/
theorem qampErr_floor (lam : ℂ) (a0 a1 a2 q0 q1 q2 c K xa xb η : ℝ) (j R m : ℕ) (hη : 0 ≤ η)
    (hK : 0 ≤ K) (hx : xa ≤ xb) :
    qampErr lam a0 a1 a2 q0 q1 q2 c K xa xb 0 0 η j R m ≤
      η * (‖lam‖ * (K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)))) := by
  unfold qampErr
  split_ifs
  · rw [xmomentShiftErr_zero]; simp; positivity
  · rw [xmomentReflErr_zero]; simp; positivity
  · rw [xmomentShiftErr_zero, zero_add, sub_neg_eq_add, zero_add, abs_of_nonneg hη]
    apply le_of_eq; ring

theorem qamp_sum_floor (γ : ℂ) (lamf : ℕ → ℂ) (a0 a1 a2 : ℕ → ℝ) (q0 q1 q2 c K xa xb η : ℝ) (j R m b : ℕ)
    (hη : 0 ≤ η) (hK : 0 ≤ K) (hx : xa ≤ xb) :
    ∑ i ∈ range b, qampErr (lamf i) (a0 i) (a1 i) (a2 i) q0 q1 q2 c K xa xb 0 0 η j R m ≤
      η * (K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)) * ∑ i ∈ range b, ‖lamf i‖) := by
  calc _ ≤ ∑ i ∈ range b, η * (‖lamf i‖ * (K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)))) :=
        Finset.sum_le_sum (fun i _ => qampErr_floor _ _ _ _ q0 q1 q2 c K xa xb η j R m hη hK hx)
    _ = _ := by rw [← Finset.mul_sum, ← Finset.sum_mul]; ring

theorem kwinErrD_floor (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ) (hδ : 0 ≤ δ) (hη : 0 ≤ η) (hK : 0 ≤ K) (hx : xa ≤ xb) :
    kwinErrD τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb 0 0 δ η j R m b ≤
      δ * (K ^ j * K * ((xb - xa) * ‖γ‖)) +
      η * (K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)) * ∑ i ∈ range b, ‖γ * bdLam τ b i‖) := by
  unfold kwinErrD
  simp only [xmomentShiftErr_zero, xmomentReflErr_zero, mul_zero, Finset.sum_const_zero, add_zero, zero_add]
  have h1 := qamp_sum_floor γ (fun i => γ * bdLam τ b i) (fun i => b0 + bdA0 τ β (u0 + β * xa) xa b i) (fun i => b1 + bdA1 τ β (u0 + β * xa) xa b i) (fun _ => b2 + bdA2 τ β) q0 q1 q2 c K xa xb η j R m b hη hK hx
  have h3 : K ^ j * K * ((xb - xa) * (‖γ‖ * δ)) = δ * (K ^ j * K * ((xb - xa) * ‖γ‖)) := by ring
  linarith

theorem kwinErrDc_floor (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ) (hδ : 0 ≤ δ) (hη : 0 ≤ η) (hK : 0 ≤ K) (hx : xa ≤ xb) :
    kwinErrDc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb 0 0 δ η j R m b ≤
      δ * (K ^ j * K * ((xb - xa) * ‖γ‖)) +
      η * (K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)) * ∑ i ∈ range b, ‖γ * bdLam τ b i‖) := by
  unfold kwinErrDc
  simp only [xmomentShiftErr_zero, xmomentReflErr_zero, mul_zero, Finset.sum_const_zero, add_zero, zero_add]
  have h1 := qamp_sum_floor γ (fun i => γ * bdLam τ b i) (fun i => b0 + -(bdA0 τ β (u0 + β * xa) xa b i)) (fun i => b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) (fun _ => b2 + -(bdA2 τ β)) q0 q1 q2 c K xa xb η j R m b hη hK hx
  have h3 : K ^ j * K * ((xb - xa) * (‖γ‖ * δ)) = δ * (K ^ j * K * ((xb - xa) * ‖γ‖)) := by ring
  linarith

theorem kwinErrP_floor (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ) (hδ : 0 ≤ δ) (hη : 0 ≤ η) (hK : 0 ≤ K) (hx : xa ≤ xb) :
    kwinErrP τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb 0 0 δ η j R m b ≤
      δ * (K ^ j * K * ((xb - xa) * ‖γ‖)) +
      η * (K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)) * ∑ i ∈ range b, ‖γ * bdLam τ b i‖) := by
  unfold kwinErrP
  simp only [xmomentShiftErr_zero, xmomentReflErr_zero, mul_zero, Finset.sum_const_zero, add_zero, zero_add]
  have h1 := qamp_sum_floor γ (fun i => γ * bdLam τ b i) (fun i => b0 + bdR0 τ (-β) (u0 + β * xb) xb b i) (fun i => b1 + bdR1 τ (-β) (u0 + β * xb) xb b i) (fun _ => b2 + bdR2 τ β) q0 q1 q2 c K xa xb η j R m b hη hK hx
  have h3 : K ^ j * K * ((xb - xa) * (‖γ‖ * δ)) = δ * (K ^ j * K * ((xb - xa) * ‖γ‖)) := by ring
  linarith

theorem kwinErrPc_floor (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ) (hδ : 0 ≤ δ) (hη : 0 ≤ η) (hK : 0 ≤ K) (hx : xa ≤ xb) :
    kwinErrPc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb 0 0 δ η j R m b ≤
      δ * (K ^ j * K * ((xb - xa) * ‖γ‖)) +
      η * (K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)) * ∑ i ∈ range b, ‖γ * bdLam τ b i‖) := by
  unfold kwinErrPc
  simp only [xmomentShiftErr_zero, xmomentReflErr_zero, mul_zero, Finset.sum_const_zero, add_zero, zero_add]
  have h1 := qamp_sum_floor γ (fun i => γ * bdLam τ b i) (fun i => b0 + -(bdR0 τ (-β) (u0 + β * xb) xb b i)) (fun i => b1 + -(bdR1 τ (-β) (u0 + β * xb) xb b i)) (fun _ => b2 + -(bdR2 τ β)) q0 q1 q2 c K xa xb η j R m b hη hK hx
  have h3 : K ^ j * K * ((xb - xa) * (‖γ‖ * δ)) = δ * (K ^ j * K * ((xb - xa) * ‖γ‖)) := by ring
  linarith

theorem kwinErrZ_floor (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ) (hδ : 0 ≤ δ) (hη : 0 ≤ η) (hK : 0 ≤ K) (hx : xa ≤ xb) :
    kwinErrZ τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb 0 0 δ η B j R m b ≤
      δ * (K ^ j * K * ((xb - xa) * ‖γ‖)) +
      η * (K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)) *
        (∑ i ∈ range b, ‖γ * bdLam τ b i‖ + ‖γ‖ * |B|)) := by
  unfold kwinErrZ
  simp only [xmomentShiftErr_zero, xmomentReflErr_zero, mul_zero, Finset.sum_const_zero, add_zero, zero_add]
  have h1 := qamp_sum_floor γ (fun i => γ * bdLam τ b i) (fun i => b0 + bdA0 τ β (u0 + β * xa) xa b i) (fun i => b1 + bdA1 τ β (u0 + β * xa) xa b i) (fun _ => b2 + bdA2 τ β) q0 q1 q2 c K xa xb η j R m b hη hK hx
  have h3 : K ^ j * K * ((xb - xa) * (‖γ‖ * δ)) = δ * (K ^ j * K * ((xb - xa) * ‖γ‖)) := by ring
  have h4 : ‖γ‖ * (K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|0 - -η| * (|xa| + |xb|) ^ 2))))) ≤
      η * (K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)) * (‖γ‖ * |B|)) := by
    rw [zero_sub, neg_neg, abs_of_nonneg hη]
    have : 0 ≤ K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)) * (η * ‖γ‖) := by
      have := sub_nonneg.2 hx; positivity
    nlinarith [le_abs_self B, mul_nonneg this (sub_nonneg.2 (le_abs_self B))]
  nlinarith [h1, h3, h4]

theorem kwinErrZc_floor (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ) (hδ : 0 ≤ δ) (hη : 0 ≤ η) (hK : 0 ≤ K) (hx : xa ≤ xb) :
    kwinErrZc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb 0 0 δ η B j R m b ≤
      δ * (K ^ j * K * ((xb - xa) * ‖γ‖)) +
      η * (K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)) *
        (∑ i ∈ range b, ‖γ * bdLam τ b i‖ + ‖γ‖ * |B|)) := by
  unfold kwinErrZc
  simp only [xmomentShiftErr_zero, xmomentReflErr_zero, mul_zero, Finset.sum_const_zero, add_zero, zero_add]
  have h1 := qamp_sum_floor γ (fun i => γ * bdLam τ b i) (fun i => b0 + -(bdA0 τ β (u0 + β * xa) xa b i)) (fun i => b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) (fun _ => b2 + -(bdA2 τ β)) q0 q1 q2 c K xa xb η j R m b hη hK hx
  have h3 : K ^ j * K * ((xb - xa) * (‖γ‖ * δ)) = δ * (K ^ j * K * ((xb - xa) * ‖γ‖)) := by ring
  have h4 : ‖γ‖ * (K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|0 - -η| * (|xa| + |xb|) ^ 2))))) ≤
      η * (K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)) * (‖γ‖ * |B|)) := by
    rw [zero_sub, neg_neg, abs_of_nonneg hη]
    have : 0 ≤ K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)) * (η * ‖γ‖) := by
      have := sub_nonneg.2 hx; positivity
    nlinarith [le_abs_self B, mul_nonneg this (sub_nonneg.2 (le_abs_self B))]
  nlinarith [h1, h3, h4]

noncomputable def kwinFloorA (γ : ℂ) (K xa xb : ℝ) (j : ℕ) : ℝ := K ^ j * K * ((xb - xa) * ‖γ‖)

noncomputable def kwinFloorB (τ : ℝ) (γ : ℂ) (K xa xb B : ℝ) (j b : ℕ) : ℝ :=
  K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)) *
        (∑ i ∈ range b, ‖γ * bdLam τ b i‖ + ‖γ‖ * |B|)

theorem kwinErrAll_floor (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (hδ : 0 ≤ δ) (hη : 0 ≤ η) (hK : 0 ≤ K) (hx : xa ≤ xb) :
    kwinErrAll τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb 0 0 δ η B j R m b ≤
      δ * kwinFloorA γ K xa xb j + η * kwinFloorB τ γ K xa xb B j b := by
  have hC : 0 ≤ K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)) := by
    have := sub_nonneg.2 hx; positivity
  have hS : 0 ≤ ‖γ‖ * |B| := by positivity
  unfold kwinErrAll kwinFloorA kwinFloorB
  split_ifs
  · have := kwinErrD_floor τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b hδ hη hK hx
    nlinarith [mul_nonneg hη (mul_nonneg hC hS)]
  · have := kwinErrP_floor τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b hδ hη hK hx
    nlinarith [mul_nonneg hη (mul_nonneg hC hS)]
  · have := kwinErrZ_floor τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B j R m b hδ hη hK hx
    linarith

theorem kwinErrAllc_floor (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (hδ : 0 ≤ δ) (hη : 0 ≤ η) (hK : 0 ≤ K) (hx : xa ≤ xb) :
    kwinErrAllc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb 0 0 δ η B j R m b ≤
      δ * kwinFloorA γ K xa xb j + η * kwinFloorB τ γ K xa xb B j b := by
  have hC : 0 ≤ K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)) := by
    have := sub_nonneg.2 hx; positivity
  have hS : 0 ≤ ‖γ‖ * |B| := by positivity
  unfold kwinErrAllc kwinFloorA kwinFloorB
  split_ifs
  · have := kwinErrDc_floor τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b hδ hη hK hx
    nlinarith [mul_nonneg hη (mul_nonneg hC hS)]
  · have := kwinErrPc_floor τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b hδ hη hK hx
    nlinarith [mul_nonneg hη (mul_nonneg hC hS)]
  · have := kwinErrZc_floor τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B j R m b hδ hη hK hx
    linarith

theorem rSub_mono (u0 β xa xb : ℝ) (n0 : ℤ) (m : ℕ) (hβ : 0 < β) :
    rSub u0 β xa xb n0 m ≤ rSub u0 β xa xb n0 (m + 1) := by
  rw [rSub_succ]
  have := pClamp_mono u0 β xa xb n0 (m / 20) hβ
  have : 0 ≤ (pClamp u0 β xa xb n0 (m / 20 + 1) - pClamp u0 β xa xb n0 (m / 20)) / 20 := by
    apply div_nonneg (by linarith) (by norm_num)
  linarith

noncomputable def lvFloorA (γ : ℂ) (u β K xa xb : ℝ) (j : ℕ) (n0 : ℤ) (N : ℕ) : ℝ :=
  ∑ i ∈ range (20 * N), kwinFloorA γ K (rSub u β xa xb n0 i) (rSub u β xa xb n0 (i + 1)) j

noncomputable def lvFloorB (cj : Bool) (τ : ℝ) (γ : ℂ) (u β K xa xb δ : ℝ) (j : ℕ) (n0 : ℤ) (N : ℕ) : ℝ :=
  ∑ i ∈ range (20 * N), kwinFloorB τ γ K (rSub u β xa xb n0 i) (rSub u β xa xb n0 (i + 1))
    (lvB τ u β xa xb δ n0 i) j (n0 + ((i / 20 : ℕ) : ℤ)).natAbs

theorem lvErrP_floor (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ)
    (n0 : ℤ) (N : ℕ) (hβ : 0 < β) (hδ : 0 ≤ δ) (hη : 0 ≤ η) (hK : 0 ≤ K) :
    lvErrP cj τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb 0 0 δ η j R m n0 N ≤
      δ * lvFloorA γ u β K xa xb j n0 N + η * lvFloorB cj τ γ u β K xa xb δ j n0 N := by
  unfold lvErrP lvFloorA lvFloorB
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum (fun i _ => ?_)
  split_ifs
  · exact kwinErrAllc_floor (hδ := hδ) (hη := hη) (hK := hK) (hx := rSub_mono _ _ _ _ _ _ hβ) ..
  · exact kwinErrAll_floor (hδ := hδ) (hη := hη) (hK := hK) (hx := rSub_mono _ _ _ _ _ _ hβ) ..

noncomputable def zeroFloorB (τ : ℝ) (γ : ℂ) (u K xa xb δ : ℝ) (j : ℕ) : ℝ :=
  kwinFloorB τ γ K xa xb (zeroBnd τ u δ xa xb) j (⌊u + 1 / 2⌋).natAbs

theorem zeroErr_floor (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ)
    (hδ : 0 ≤ δ) (hη : 0 ≤ η) (hK : 0 ≤ K) (hx : xa ≤ xb) :
    zeroErr cj τ γ b0 b1 b2 u q0 q1 q2 c K xa xb 0 0 δ η j R m ≤
      δ * kwinFloorA γ K xa xb j + η * zeroFloorB τ γ u K xa xb δ j := by
  unfold zeroErr zeroFloorB
  split_ifs
  · exact kwinErrAllc_floor (hδ := hδ) (hη := hη) (hK := hK) (hx := hx) ..
  · exact kwinErrAll_floor (hδ := hδ) (hη := hη) (hK := hK) (hx := hx) ..

noncomputable def ktFloorA (t : KTd) (K xa xb : ℝ) (j : ℕ) : ℝ :=
  if 0 < t.β then lvFloorA t.γ t.u0 t.β K xa xb j (nOf t.u0 t.β xa) (NOf t.u0 t.β xa xb)
  else if t.β < 0 then lvFloorA t.γ (-t.u0) (-t.β) K xa xb j (nOf (-t.u0) (-t.β) xa) (NOf (-t.u0) (-t.β) xa xb)
  else kwinFloorA t.γ K xa xb j

noncomputable def ktFloorB (τ : ℝ) (t : KTd) (K xa xb δ : ℝ) (j : ℕ) : ℝ :=
  if 0 < t.β then lvFloorB t.cj τ t.γ t.u0 t.β K xa xb δ j (nOf t.u0 t.β xa) (NOf t.u0 t.β xa xb)
  else if t.β < 0 then lvFloorB t.cj τ t.γ (-t.u0) (-t.β) K xa xb δ j (nOf (-t.u0) (-t.β) xa) (NOf (-t.u0) (-t.β) xa xb)
  else zeroFloorB τ t.γ t.u0 K xa xb δ j

theorem ktErr_floor (τ : ℝ) (t : KTd) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ)
    (hδ : 0 ≤ δ) (hη : 0 ≤ η) (hK : 0 ≤ K) (hx : xa ≤ xb) :
    ktErr τ t q0 q1 q2 c K xa xb 0 0 δ η j R m ≤
      δ * ktFloorA t K xa xb j + η * ktFloorB τ t K xa xb δ j := by
  unfold ktErr ktFloorA ktFloorB
  split_ifs with h1 h2
  · exact lvErrP_floor (hβ := h1) (hδ := hδ) (hη := hη) (hK := hK) ..
  · exact lvErrP_floor (hβ := by linarith) (hδ := hδ) (hη := hη) (hK := hK) ..
  · exact zeroErr_floor (hδ := hδ) (hη := hη) (hK := hK) (hx := hx) ..

noncomputable def schedFloorA (s0 : RecipState) (n0 L : ℕ) (K xa xb : ℝ) (j : ℕ) : ℝ :=
  ∑ l ∈ range L, (ktFloorA (lvTerm1 s0 n0 l) K xa xb j + ktFloorA (lvTerm2 s0 l) K xa xb j)

noncomputable def schedFloorB (s0 : RecipState) (n0 L : ℕ) (K xa xb δ : ℝ) (j : ℕ) : ℝ :=
  ∑ l ∈ range L,
    (ktFloorB |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| (lvTerm1 s0 n0 l) K xa xb δ j +
      ktFloorB |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| (lvTerm2 s0 l) K xa xb δ j)

theorem schedRemErr_floor (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ)
    (hδ : 0 ≤ δ) (hη : 0 ≤ η) (hK : 0 ≤ K) (hx : xa ≤ xb) :
    schedRemErr s0 n0 L q0 q1 q2 c K xa xb 0 0 δ η j R m ≤
      δ * schedFloorA s0 n0 L K xa xb j + η * schedFloorB s0 n0 L K xa xb δ j := by
  unfold schedRemErr schedFloorA schedFloorB
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum (fun l _ => ?_)
  have h1 := ktErr_floor |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| (lvTerm1 s0 n0 l)
    q0 q1 q2 c K xa xb δ η j R m hδ hη hK hx
  have h2 := ktErr_floor |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| (lvTerm2 s0 l)
    q0 q1 q2 c K xa xb δ η j R m hδ hη hK hx
  nlinarith

theorem schedRemErr_exists (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb : ℝ) (j R m : ℕ)
    (hK : 0 ≤ K) (hx : xa ≤ xb) (T : ℝ) (hT : 0 < T) :
    ∃ ε εA δ η : ℝ, 0 < ε ∧ 0 < εA ∧ 0 < δ ∧ 0 < η ∧
      schedRemErr s0 n0 L q0 q1 q2 c K xa xb ε εA δ η j R m ≤ T := by
  set P1 := schedFloorA s0 n0 L K xa xb j with hP1
  set δ : ℝ := T / (4 * (|P1| + 1)) with hδ
  have hδ0 : 0 < δ := by positivity
  set P2 := schedFloorB s0 n0 L K xa xb δ j with hP2
  set η : ℝ := T / (4 * (|P2| + 1)) with hη
  have hη0 : 0 < η := by positivity
  have hfl := schedRemErr_floor s0 n0 L q0 q1 q2 c K xa xb δ η j R m hδ0.le hη0.le hK hx
  have h1 : δ * P1 ≤ T / 4 := by
    calc δ * P1 ≤ δ * |P1| := mul_le_mul_of_nonneg_left (le_abs_self _) hδ0.le
      _ ≤ T / 4 := by
        rw [hδ, div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num)]
        nlinarith [abs_nonneg P1, hT]
  have h2 : η * P2 ≤ T / 4 := by
    calc η * P2 ≤ η * |P2| := mul_le_mul_of_nonneg_left (le_abs_self _) hη0.le
      _ ≤ T / 4 := by
        rw [hη, div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num)]
        nlinarith [abs_nonneg P2, hT]
  have hc := schedRemErr_continuous s0 n0 L q0 q1 q2 c K xa xb δ η j R m
  have hlt : schedRemErr s0 n0 L q0 q1 q2 c K xa xb 0 0 δ η j R m < T := by linarith
  have hev : ∀ᶠ p : ℝ × ℝ in nhds (0, 0),
      schedRemErr s0 n0 L q0 q1 q2 c K xa xb p.1 p.2 δ η j R m < T :=
    hc.continuousAt.eventually_lt continuousAt_const hlt
  obtain ⟨r, hr, hball⟩ := Metric.mem_nhds_iff.1 hev
  refine ⟨r / 2, r / 2, δ, η, by positivity, by positivity, hδ0, hη0, ?_⟩
  have : ((r / 2, r / 2) : ℝ × ℝ) ∈ Metric.ball ((0, 0) : ℝ × ℝ) r := by
    rw [Metric.mem_ball, Prod.dist_eq]
    have : dist (r / 2) (0 : ℝ) = r / 2 := by
      rw [Real.dist_eq, sub_zero, abs_of_pos (by positivity)]
    simp only [this, max_self]
    linarith
  exact (hball this).le

end ThreeTen
end DirichletDivisor
