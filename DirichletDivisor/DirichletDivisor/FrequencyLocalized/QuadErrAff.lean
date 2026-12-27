module

public import DirichletDivisor.FrequencyLocalized.QuadErrCont

@[expose] public section

set_option linter.style.whitespace false

/-!
# The rem ledger is affine in the evaluator accuracies `(ε, εA)`
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

def AffE (f : ℝ → ℝ → ℝ) : Prop :=
  ∀ ε εA, f ε εA = f 0 0 + ε * (f 1 0 - f 0 0) + εA * (f 0 1 - f 0 0)

theorem AffE.const (a : ℝ) : AffE (fun _ _ => a) := fun _ _ => by ring

theorem AffE.add {f g : ℝ → ℝ → ℝ} (hf : AffE f) (hg : AffE g) : AffE (fun a b => f a b + g a b) := by
  intro a b
  simp only
  rw [hf a b, hg a b, hf 0 0, hg 0 0, hf 1 0, hg 1 0, hf 0 1, hg 0 1]
  simp only [mul_zero, zero_add, add_zero, sub_self, mul_one, one_mul]
  ring_nf

theorem AffE.mul_left {f : ℝ → ℝ → ℝ} (hf : AffE f) (c : ℝ) : AffE (fun a b => c * f a b) := by
  intro a b
  simp only
  rw [hf a b]
  ring_nf

theorem AffE.sum {ι : Type*} (s : Finset ι) {f : ι → ℝ → ℝ → ℝ} (hf : ∀ i ∈ s, AffE (f i)) :
    AffE (fun a b => ∑ i ∈ s, f i a b) := by
  classical
  induction s using Finset.induction_on with
  | empty => intro a b; simp
  | insert x s hx ih =>
    have h1 : AffE (fun a b => f x a b + ∑ i ∈ s, f i a b) :=
      (hf x (Finset.mem_insert_self _ _)).add (ih (fun i hi => hf i (Finset.mem_insert_of_mem hi)))
    intro a b
    have := h1 a b
    simpa [Finset.sum_insert hx] using this

theorem AffE.eps : AffE (fun a _ => a) := fun a b => by simp
theorem AffE.epsA : AffE (fun _ b => b) := fun a b => by simp

theorem AffE.congr {f g : ℝ → ℝ → ℝ} (h : ∀ a b, f a b = g a b) (hg : AffE g) : AffE f := by
  intro a b; rw [h a b, h 0 0, h 1 0, h 0 1]; exact hg a b

theorem xmomentErr_aff (η α β θ c K w : ℝ) (j r : ℕ) :
    AffE (fun e eA => xmomentErr η α β θ c K w eA j r (fun _ => e)) := by
  have : ∀ e eA, xmomentErr η α β θ c K w eA j r (fun _ => e) = 
    (∑ i ∈ Finset.range (r + 1), ‖(momAP ((α : ℂ) / (2 * (β : ℂ))) ((-(θ : ℂ)) / (2 * (β : ℂ)))
        (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) r).coeff i‖) * e +
    ((∑ i ∈ Finset.range (r + 1), ‖(momCP ((α : ℂ) / (2 * (β : ℂ))) ((-(θ : ℂ)) / (2 * (β : ℂ)))
        (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) (w : ℂ) r).coeff i‖) +
     (∑ i ∈ Finset.range (r + 1), ‖(momDP ((α : ℂ) / (2 * (β : ℂ))) ((-(θ : ℂ)) / (2 * (β : ℂ)))
        (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) r).coeff i‖)) * eA := by
    intro e eA
    unfold xmomentErr
    simp only [← Finset.sum_mul]
    ring
  intro e eA
  simp only []
  rw [this e eA, this 0 0, this 1 0, this 0 1]
  ring

theorem xmomentShiftErr_aff (η α β c K xa xb : ℝ) (j r R m : ℕ) :
    AffE (fun e eA => xmomentShiftErr η α β c K xa xb e eA j r R m) := by
  unfold xmomentShiftErr; exact xmomentErr_aff _ _ _ _ _ _ _ _ _

theorem xmomentReflErr_aff (η α β c K xa xb : ℝ) (j r R m : ℕ) :
    AffE (fun e eA => xmomentReflErr η α β c K xa xb e eA j r R m) := by
  unfold xmomentReflErr; exact xmomentErr_aff _ _ _ _ _ _ _ _ _

theorem qampErr_aff (lam : ℂ) (a0 a1 a2 q0 q1 q2 c K xa xb η : ℝ) (j R m : ℕ) :
    AffE (fun e eA => qampErr lam a0 a1 a2 q0 q1 q2 c K xa xb e eA η j R m) := by
  unfold qampErr
  split_ifs
  · exact (xmomentShiftErr_aff _ _ _ _ _ _ _ _ _ _ _).mul_left _
  · exact (xmomentReflErr_aff _ _ _ _ _ _ _ _ _ _ _).mul_left _
  · exact (((xmomentShiftErr_aff _ _ _ _ _ _ _ _ _ _ _).add (AffE.const _))).mul_left _

theorem kwinErrD_aff (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ) :
    AffE (fun e eA => kwinErrD τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b) := by
  unfold kwinErrD
  refine (AffE.add (AffE.add ?_ ?_) (AffE.const _))
  · refine AffE.mul_left (AffE.sum _ (fun k _ => ?_)) _
    exact (xmomentShiftErr_aff _ _ _ _ _ _ _ _ _ _ _).mul_left _
  · exact AffE.sum _ (fun i _ => qampErr_aff _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)

theorem kwinErrDc_aff (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ) :
    AffE (fun e eA => kwinErrDc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b) := by
  unfold kwinErrDc
  refine (AffE.add (AffE.add ?_ ?_) (AffE.const _))
  · refine AffE.mul_left (AffE.sum _ (fun k _ => ?_)) _
    exact (xmomentShiftErr_aff _ _ _ _ _ _ _ _ _ _ _).mul_left _
  · exact AffE.sum _ (fun i _ => qampErr_aff _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)

theorem kwinErrP_aff (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ) :
    AffE (fun e eA => kwinErrP τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b) := by
  unfold kwinErrP
  refine (AffE.add (AffE.add ?_ ?_) (AffE.const _))
  · refine AffE.mul_left (AffE.sum _ (fun k _ => ?_)) _
    exact (xmomentReflErr_aff _ _ _ _ _ _ _ _ _ _ _).mul_left _
  · exact AffE.sum _ (fun i _ => qampErr_aff _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)

theorem kwinErrPc_aff (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ) :
    AffE (fun e eA => kwinErrPc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b) := by
  unfold kwinErrPc
  refine (AffE.add (AffE.add ?_ ?_) (AffE.const _))
  · refine AffE.mul_left (AffE.sum _ (fun k _ => ?_)) _
    exact (xmomentReflErr_aff _ _ _ _ _ _ _ _ _ _ _).mul_left _
  · exact AffE.sum _ (fun i _ => qampErr_aff _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)

theorem kwinErrZ_aff (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ) :
    AffE (fun e eA => kwinErrZ τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) := by
  unfold kwinErrZ
  refine (AffE.add (AffE.add ?_ ?_) (AffE.const _))
  · refine AffE.mul_left (AffE.add ?_ (AffE.const _)) _
    exact AffE.sum _ (fun k _ => (xmomentShiftErr_aff _ _ _ _ _ _ _ _ _ _ _).mul_left _)
  · exact AffE.sum _ (fun i _ => qampErr_aff _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)

theorem kwinErrZc_aff (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ) :
    AffE (fun e eA => kwinErrZc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) := by
  unfold kwinErrZc
  refine (AffE.add (AffE.add ?_ ?_) (AffE.const _))
  · refine AffE.mul_left (AffE.add ?_ (AffE.const _)) _
    exact AffE.sum _ (fun k _ => (xmomentShiftErr_aff _ _ _ _ _ _ _ _ _ _ _).mul_left _)
  · exact AffE.sum _ (fun i _ => qampErr_aff _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)

theorem kwinErrAll_aff (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ) :
    AffE (fun e eA => kwinErrAll τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) := by
  unfold kwinErrAll
  split_ifs
  · exact kwinErrD_aff _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
  · exact kwinErrP_aff _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
  · exact kwinErrZ_aff _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

theorem kwinErrAllc_aff (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ) :
    AffE (fun e eA => kwinErrAllc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) := by
  unfold kwinErrAllc
  split_ifs
  · exact kwinErrDc_aff _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
  · exact kwinErrPc_aff _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
  · exact kwinErrZc_aff _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

theorem zeroErr_aff (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ) :
    AffE (fun e eA => zeroErr cj τ γ b0 b1 b2 u q0 q1 q2 c K xa xb e eA δ η j R m) := by
  unfold zeroErr
  split_ifs
  · apply kwinErrAllc_aff
  · apply kwinErrAll_aff

theorem lvErrP_aff (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ)
    (n0 : ℤ) (N : ℕ) :
    AffE (fun e eA => lvErrP cj τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb e eA δ η j R m n0 N) := by
  unfold lvErrP
  refine AffE.sum _ (fun i _ => ?_)
  split_ifs
  · apply kwinErrAllc_aff
  · apply kwinErrAll_aff

theorem ktErr_aff (τ : ℝ) (t : KTd) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ) :
    AffE (fun e eA => ktErr τ t q0 q1 q2 c K xa xb e eA δ η j R m) := by
  unfold ktErr
  split_ifs
  · apply lvErrP_aff
  · apply lvErrP_aff
  · apply zeroErr_aff

theorem schedRemErr_aff (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ) :
    AffE (fun e eA => schedRemErr s0 n0 L q0 q1 q2 c K xa xb e eA δ η j R m) := by
  unfold schedRemErr
  refine AffE.sum _ (fun l _ => ?_)
  exact AffE.add (by apply ktErr_aff) (by apply ktErr_aff)

/-- Explicit accuracy parameters for the rem ledger. -/
noncomputable def remParDelta (s0 : RecipState) (n0 L : ℕ) (K xa xb : ℝ) (j : ℕ) (T : ℝ) : ℝ :=
  T / (4 * (|schedFloorA s0 n0 L K xa xb j| + 1))

noncomputable def remParEta (s0 : RecipState) (n0 L : ℕ) (K xa xb : ℝ) (j : ℕ) (T : ℝ) : ℝ :=
  T / (4 * (|schedFloorB s0 n0 L K xa xb (remParDelta s0 n0 L K xa xb j T) j| + 1))

noncomputable def remParEps (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb : ℝ) (j R m : ℕ) (T : ℝ) : ℝ :=
  T / (4 * (|schedRemErr s0 n0 L q0 q1 q2 c K xa xb 1 0 (remParDelta s0 n0 L K xa xb j T)
      (remParEta s0 n0 L K xa xb j T) j R m -
    schedRemErr s0 n0 L q0 q1 q2 c K xa xb 0 0 (remParDelta s0 n0 L K xa xb j T)
      (remParEta s0 n0 L K xa xb j T) j R m| + 1))

noncomputable def remParEpsA (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb : ℝ) (j R m : ℕ) (T : ℝ) : ℝ :=
  T / (4 * (|schedRemErr s0 n0 L q0 q1 q2 c K xa xb 0 1 (remParDelta s0 n0 L K xa xb j T)
      (remParEta s0 n0 L K xa xb j T) j R m -
    schedRemErr s0 n0 L q0 q1 q2 c K xa xb 0 0 (remParDelta s0 n0 L K xa xb j T)
      (remParEta s0 n0 L K xa xb j T) j R m| + 1))

theorem schedRemErr_param (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb : ℝ) (j R m : ℕ)
    (hK : 0 ≤ K) (hx : xa ≤ xb) (T : ℝ) (hT : 0 < T) :
    0 < remParDelta s0 n0 L K xa xb j T ∧ 0 < remParEta s0 n0 L K xa xb j T ∧
    0 < remParEps s0 n0 L q0 q1 q2 c K xa xb j R m T ∧ 0 < remParEpsA s0 n0 L q0 q1 q2 c K xa xb j R m T ∧
    schedRemErr s0 n0 L q0 q1 q2 c K xa xb (remParEps s0 n0 L q0 q1 q2 c K xa xb j R m T)
      (remParEpsA s0 n0 L q0 q1 q2 c K xa xb j R m T) (remParDelta s0 n0 L K xa xb j T)
      (remParEta s0 n0 L K xa xb j T) j R m ≤ T := by
  set P1 := schedFloorA s0 n0 L K xa xb j with hP1
  set δ := remParDelta s0 n0 L K xa xb j T with hδ
  have hδ0 : 0 < δ := by rw [hδ]; unfold remParDelta; positivity
  set P2 := schedFloorB s0 n0 L K xa xb δ j with hP2
  set η := remParEta s0 n0 L K xa xb j T with hη
  have hη0 : 0 < η := by rw [hη]; unfold remParEta; positivity
  set F : ℝ → ℝ → ℝ := fun e eA => schedRemErr s0 n0 L q0 q1 q2 c K xa xb e eA δ η j R m with hF
  have hA : AffE F := by rw [hF]; apply schedRemErr_aff
  set a := F 1 0 - F 0 0
  set b := F 0 1 - F 0 0
  have hε0 : 0 < remParEps s0 n0 L q0 q1 q2 c K xa xb j R m T := by unfold remParEps; positivity
  have hεA0 : 0 < remParEpsA s0 n0 L q0 q1 q2 c K xa xb j R m T := by unfold remParEpsA; positivity
  refine ⟨hδ0, hη0, hε0, hεA0, ?_⟩
  have hfl := schedRemErr_floor s0 n0 L q0 q1 q2 c K xa xb δ η j R m hδ0.le hη0.le hK hx
  have h1 : δ * P1 ≤ T / 4 := by
    calc δ * P1 ≤ δ * |P1| := mul_le_mul_of_nonneg_left (le_abs_self _) hδ0.le
      _ ≤ T / 4 := by
        rw [hδ]; unfold remParDelta
        rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num)]
        nlinarith [abs_nonneg P1, hT]
  have h2 : η * P2 ≤ T / 4 := by
    calc η * P2 ≤ η * |P2| := mul_le_mul_of_nonneg_left (le_abs_self _) hη0.le
      _ ≤ T / 4 := by
        rw [hη]; unfold remParEta
        rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num)]
        nlinarith [abs_nonneg P2, hT]
  have h3 : remParEps s0 n0 L q0 q1 q2 c K xa xb j R m T * a ≤ T / 4 := by
    calc _ ≤ remParEps s0 n0 L q0 q1 q2 c K xa xb j R m T * |a| :=
          mul_le_mul_of_nonneg_left (le_abs_self _) (by unfold remParEps; positivity)
      _ ≤ T / 4 := by
        unfold remParEps
        rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num)]
        nlinarith [abs_nonneg a, hT]
  have h4 : remParEpsA s0 n0 L q0 q1 q2 c K xa xb j R m T * b ≤ T / 4 := by
    calc _ ≤ remParEpsA s0 n0 L q0 q1 q2 c K xa xb j R m T * |b| :=
          mul_le_mul_of_nonneg_left (le_abs_self _) (by unfold remParEpsA; positivity)
      _ ≤ T / 4 := by
        unfold remParEpsA
        rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num)]
        nlinarith [abs_nonneg b, hT]
  have := hA (remParEps s0 n0 L q0 q1 q2 c K xa xb j R m T) (remParEpsA s0 n0 L q0 q1 q2 c K xa xb j R m T)
  simp only [hF] at this hfl ⊢
  linarith

end ThreeTen
end DirichletDivisor
